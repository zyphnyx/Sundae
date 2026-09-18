"""Rebind captured source units; never present this as live qualification."""
import hashlib
import json
from dataclasses import replace
from scripts.concise_answers_diagnosis import OUT, ROOT, payload, save
from scripts.probe_concise_canonical import hydrate
from app.services.query_orchestrator import PlannedRetrieval
from app.services.rag_pipeline import _bind_parent_slots
from app.services.citation_utils import build_slot_owned_canonical_draft
from app.services.grounded_answer import finalize_generated_answer


def main():
    rows = []
    for path in sorted(OUT.glob("qualification-20260909-CONCISE-*.json")):
        trace = json.loads(path.read_text(encoding="utf-8"))
        if trace["measurements"]["strategy"] not in {"validated_model", "source_quality_degraded"}:
            continue
        original = hydrate(PlannedRetrieval, trace["turn"]["planned"])
        supplied = trace.get("generation_trace", {}).get("canonical_answer_draft")
        control = finalize_generated_answer(trace["generator_output"], original, canonical_draft=supplied)
        assert control.answer == trace["turn"]["answer"], trace["case_id"]
        parents = [_bind_parent_slots(replace(p, slot_evidence_bindings=()), original.plan.evidence_slot_plan.required_slots)
                   for p in original.rag_result.parent_chunks]
        changed = any(a.slot_evidence_bindings != b.slot_evidence_bindings
                      for a, b in zip(parents, original.rag_result.parent_chunks))
        planned = replace(original, rag_result=replace(original.rag_result, parent_chunks=parents))
        if changed:
            supplied = build_slot_owned_canonical_draft(
                query_text=planned.plan.standalone_query,
                source_texts=planned.rag_result.surviving_texts,
                slot_plan=planned.plan.evidence_slot_plan,
                source_metadata=parents, answer_spec=planned.plan.answer_spec)
        final = finalize_generated_answer(trace["generator_output"], planned, canonical_draft=supplied)
        rows.append({"id": trace["case_id"], "unchanged_state_parity": True,
                     "bindings_changed": changed, "live_answer": trace["turn"]["answer"],
                     "replay_answer": final.answer, "replay": payload(final),
                     "same_answer": trace["turn"]["answer"] == final.answer})
    previous = json.loads((OUT / "qualification-20260909-fingerprint.json").read_text())
    current = {p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in previous}
    save("qualification-20260909-predicate-replay.json", {
        "execution_kind": "captured_input_rebinding_projection_not_live",
        "production_sha256": current, "cases": rows})
    print(json.dumps({"replayed": len(rows), "changed_answers": [r["id"] for r in rows if not r["same_answer"]]}))


if __name__ == "__main__":
    main()
