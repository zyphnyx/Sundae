"""Offline planning/binding projection; never a live qualification score."""
import json
import sys
from dataclasses import replace
from scripts.concise_answers_diagnosis import OUT, payload, save
from scripts.probe_concise_canonical import hydrate
from app.services.query_orchestrator import PlannedRetrieval
from app.services.evidence_slots import build_evidence_slot_plan
from app.services.rag_pipeline import _bind_parent_slots
from app.services.citation_utils import build_slot_owned_canonical_draft


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    rows = []
    for number in (15, 16, 17, 18, 19, 20, 21, 22, 23):
        trace = json.loads((OUT / f"qualification-20260909-CONCISE-{number:02}.json").read_text(encoding="utf-8"))
        captured = hydrate(PlannedRetrieval, trace["turn"]["planned"])
        old = captured.plan
        slots = build_evidence_slot_plan(old.standalone_query, old.effective_classification,
                                        old.answer_spec, captured.locator_plan)
        # Failed acquisition intentionally discarded some parents. Only use
        # authoritative structural objects that actually survived capture.
        navigation = captured.structural_navigation
        parents = (navigation.parent_chunks if navigation else ()) or captured.rag_result.parent_chunks
        bound = [_bind_parent_slots(replace(p, slot_evidence_bindings=()), slots.required_slots) for p in parents]
        draft = build_slot_owned_canonical_draft(query_text=old.standalone_query,
            source_texts=[p.text for p in bound], source_metadata=bound,
            slot_plan=slots, answer_spec=old.answer_spec) if bound else None
        rows.append({"id": trace["case_id"], "live_answer": trace["turn"]["answer"],
            "old_slots": payload(old.evidence_slot_plan), "new_slots": payload(slots),
            "captured_parent_count": len(parents), "bound_parent_count": sum(bool(p.slot_evidence_bindings) for p in bound),
            "projection_answer": draft.rendered_answer if draft else None,
            "bindings": [payload(b) for p in bound for b in p.slot_evidence_bindings],
            "limitation": "Planning/binding/canonical projection only; no acquisition or generation rerun"})
        print(trace["case_id"], [(s.property, s.obligation_kind) for s in slots.required_slots],
              "captured_parents", len(parents), "draft", bool(draft))
    save("operation-scope-probes.json", {"execution_kind": "offline_projection_not_live", "cases": rows})


if __name__ == "__main__":
    main()
