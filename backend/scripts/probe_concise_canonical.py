"""Captured-state diagnosis only: no retrieval/model calls or product edits."""
import dataclasses
import enum
import json
import sys
import types
import typing
from scripts.concise_answers_diagnosis import OUT, payload, save
from app.services.query_orchestrator import PlannedRetrieval, build_query_plan
from app.services.grounded_answer import finalize_generated_answer
from app.services.citation_utils import build_server_validated_canonical_draft


def hydrate(kind, value):
    if value is None:
        return None
    origin = typing.get_origin(kind)
    args = typing.get_args(kind)
    if origin in (typing.Union, types.UnionType):
        for candidate in args:
            if candidate is type(None):
                continue
            try:
                return hydrate(candidate, value)
            except (TypeError, ValueError, KeyError):
                pass
        return value
    if origin in (list, tuple):
        result = [hydrate(args[0] if args else typing.Any, item) for item in value]
        return tuple(result) if origin is tuple else result
    if isinstance(kind, type) and issubclass(kind, enum.Enum):
        return kind(value)
    if dataclasses.is_dataclass(kind):
        hints = typing.get_type_hints(kind)
        return kind(**{field.name: hydrate(hints.get(field.name, typing.Any), value[field.name])
                       for field in dataclasses.fields(kind) if field.name in value})
    return value


def main():
    result = []
    for case_id in ("01", "04", "07", "09", "10"):
        trace = json.loads((OUT / f"live-CONCISE-{case_id}.json").read_text(encoding="utf-8"))
        planned = hydrate(PlannedRetrieval, trace["turn"]["planned"])
        raw = trace["generator_output"]
        supplied = trace.get("generation_trace", {}).get("canonical_answer_draft")
        replay = finalize_generated_answer(raw, planned, canonical_draft=supplied)
        same = replay.answer == trace["turn"]["answer"]
        assert same, f"Replay fidelity failed for {case_id}"
        probes = []
        for label, answer in [("unchanged_model_output", raw), ("first_model_bullet_only", raw.splitlines()[0])]:
            draft = build_server_validated_canonical_draft(
                answer, planned.rag_result.surviving_texts,
                query_text=planned.plan.standalone_query,
                slot_plan=planned.plan.evidence_slot_plan,
                source_metadata=planned.rag_result.parent_chunks,
                query_intent=planned.plan.effective_intent,
                answer_contract=planned.plan.answer_contract,
                answer_spec=planned.plan.answer_spec,
                allow_source_owned_fallback=False,
            )
            probes.append({"label": label, "input": answer,
                           "accepted_without_source_fallback": draft is not None,
                           "draft": payload(draft)})
        result.append({"case_id": trace["case_id"], "replay_live_answer_equal": same,
                       "raw_answer": raw, "supplied_canonical_answer": supplied.get("rendered_answer") if supplied else None,
                       "observed_final": trace["turn"]["answer"], "probes": probes,
                       "result_kind": "deterministic_counterfactual_not_live_candidate"})
        print(trace["case_id"], "parity", same, [(p["label"], p["accepted_without_source_fallback"]) for p in probes])
    save("canonical-probes.json", result)
    specs = []
    for query in ["Sundae รับไฟล์ PDF ขนาดสูงสุดเท่าไร", "ตอบสั้น ๆ ว่า Sundae รับไฟล์ PDF ขนาดสูงสุดเท่าไร",
                  "อธิบายรายละเอียดการรองรับ PDF ของ Sundae", "คัดลอกข้อ 17 ตามต้นฉบับคู่มือผลิตภัณฑ์ Sundae"]:
        plan = build_query_plan(query)
        specs.append({"query": query, "spec": payload(plan.answer_spec), "standalone_query": plan.standalone_query})
    save("detail-intent-probes.json", specs)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
