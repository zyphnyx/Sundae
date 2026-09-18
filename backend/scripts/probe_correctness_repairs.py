"""Re-plan and bind captured evidence without live retrieval or model calls."""
import json
import sys
from dataclasses import replace
from scripts.concise_answers_diagnosis import OUT, payload, save
from scripts.probe_concise_canonical import hydrate
from app.services.query_orchestrator import build_query_plan, PlannedRetrieval
from app.services.rag_pipeline import _bind_parent_slots
from app.services.citation_utils import build_slot_owned_canonical_draft

def main():
    sys.stdout.reconfigure(encoding="utf-8")
    results = []
    for n in ("07", "10", "33"):
        trace = json.loads((OUT / f"concise-final-CONCISE-{n}.json").read_text(encoding="utf-8"))
        old = hydrate(PlannedRetrieval, trace["turn"]["planned"])
        plan = build_query_plan(trace["query"])
        parents = [_bind_parent_slots(replace(p, slot_evidence_bindings=()), plan.evidence_slot_plan.required_slots)
                   for p in old.rag_result.parent_chunks]
        draft = build_slot_owned_canonical_draft(query_text=trace["query"],
            source_texts=old.rag_result.surviving_texts, source_metadata=parents,
            slot_plan=plan.evidence_slot_plan, answer_spec=plan.answer_spec)
        results.append({"id": trace["case_id"], "plan": payload(plan),
                        "parents": payload(parents), "draft": payload(draft)})
        print(trace["case_id"], plan.answer_contract, [(s.property, s.obligation_kind) for s in plan.evidence_slot_plan.slots])
        print(draft.rendered_answer if draft else "NO DRAFT")
    save("correctness-repair-probes.json", results)

if __name__ == "__main__":
    main()
