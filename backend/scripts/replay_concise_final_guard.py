"""Rebuild captured source-owned drafts after the scalar grouping safeguard.

No retrieval/model calls. These are replay results, never live qualification.
"""
import hashlib
import json
from scripts.concise_answers_diagnosis import OUT, ROOT, payload, save
from scripts.probe_concise_canonical import hydrate
from app.services.query_orchestrator import PlannedRetrieval
from app.services.citation_utils import build_slot_owned_canonical_draft
from app.services.grounded_answer import finalize_generated_answer


def main():
    rows = []
    for path in sorted(OUT.glob("concise-final-CONCISE-*.json")):
        trace = json.loads(path.read_text(encoding="utf-8"))
        if trace["measurements"]["strategy"] not in {"validated_model", "source_quality_degraded"}:
            continue
        planned = hydrate(PlannedRetrieval, trace["turn"]["planned"])
        supplied = trace.get("generation_trace", {}).get("canonical_answer_draft")
        if supplied and supplied.get("provenance_mode") == "obligation_owned_source_unit":
            supplied = build_slot_owned_canonical_draft(
                query_text=planned.plan.standalone_query,
                source_texts=planned.rag_result.surviving_texts,
                slot_plan=planned.plan.evidence_slot_plan,
                source_metadata=planned.rag_result.parent_chunks,
                answer_spec=planned.plan.answer_spec)
        final = finalize_generated_answer(trace["generator_output"], planned, canonical_draft=supplied)
        rows.append({"id": trace["case_id"], "live_answer": trace["turn"]["answer"],
                     "replay_answer": final.answer, "replay": payload(final),
                     "same": trace["turn"]["answer"] == final.answer})
    previous = json.loads((OUT / "concise-final-fingerprint.json").read_text())
    current = {p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in previous}
    save("concise-guard-replay.json", {"execution_kind": "captured_input_replay_not_live",
        "production_sha256": current, "cases": rows})
    print(json.dumps({"replayed": len(rows), "changed_answers": [r["id"] for r in rows if not r["same"]]}))


if __name__ == "__main__":
    main()
