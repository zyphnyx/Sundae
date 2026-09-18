"""Replay captured retrieval with freshly bound source units; never a live score."""
import json
import sys
from dataclasses import replace

from scripts.concise_answers_diagnosis import OUT, payload, save
from scripts.probe_concise_canonical import hydrate
from app.services.query_orchestrator import PlannedRetrieval
from app.services.rag_pipeline import _bind_parent_slots
from app.services.citation_utils import build_server_validated_canonical_draft
from app.services.grounded_answer import finalize_generated_answer


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    trace = json.loads((OUT / "live-CONCISE-09.json").read_text(encoding="utf-8"))
    planned = hydrate(PlannedRetrieval, trace["turn"]["planned"])
    parents = [_bind_parent_slots(replace(p, slot_evidence_bindings=()),
               planned.plan.evidence_slot_plan.required_slots)
               for p in planned.rag_result.parent_chunks]
    credential_bindings = [b for p in parents for b in p.slot_evidence_bindings
                           if "channel secret" in b.raw_surface]
    assert credential_bindings, "Credential source still excluded after full binding"
    for parent in parents:
        for binding in parent.slot_evidence_bindings:
            assert binding.raw_surface in parent.text
    draft = build_server_validated_canonical_draft(
        trace["generator_output"], planned.rag_result.surviving_texts,
        query_text=planned.plan.standalone_query,
        slot_plan=planned.plan.evidence_slot_plan, source_metadata=parents,
        query_intent=planned.plan.effective_intent,
        answer_contract=planned.plan.answer_contract, answer_spec=planned.plan.answer_spec)
    candidate = replace(planned, rag_result=replace(planned.rag_result, parent_chunks=parents))
    final = finalize_generated_answer(trace["generator_output"], candidate, canonical_draft=draft)
    save("correction-replay.json", {"kind": "captured_retrieval_rebinding_not_live",
        "credential_bindings": payload(credential_bindings), "draft": payload(draft),
        "final": payload(final), "baseline_answer": trace["turn"]["answer"]})
    print(final.answer)


if __name__ == "__main__":
    main()
