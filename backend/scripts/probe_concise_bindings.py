"""Prove the first source-unit exclusion without changing source or production."""
import json
import re
import sys
from scripts.concise_answers_diagnosis import OUT, payload, save
from scripts.probe_concise_canonical import hydrate
from app.services.query_orchestrator import PlannedRetrieval, build_query_plan
from app.services.rag_pipeline import _binder_summary_content_unit, extract_heading_locators

sys.stdout.reconfigure(encoding="utf-8")
findings = []
for number, anchor in [("09", "channel secret"), ("07", "แบบฟอร์ม")]:
    trace = json.loads((OUT / f"live-CONCISE-{number}.json").read_text(encoding="utf-8"))
    planned = hydrate(PlannedRetrieval, trace["turn"]["planned"])
    slot = planned.plan.evidence_slot_plan.slots[0]
    for parent in planned.rag_result.parent_chunks:
        bound = {b.source_unit_id for b in parent.slot_evidence_bindings}
        for child in parent.source_children:
            if anchor not in child.text:
                continue
            without_marker = re.sub(r"^\s*ข้อ\s*\d+\s*[.]?\s*", "", child.text)
            finding = {"case_id": trace["case_id"], "child_id": child.id, "source_text": child.text,
                "present_in_retrieved_parent": child.text in parent.text,
                "present_in_source_children": True, "received_binding": child.id in bound,
                "heading_detector_result": payload(extract_heading_locators(child.text)),
                "summary_content_allowed": _binder_summary_content_unit(slot, child.text),
                "probe_only_prefix_removed_allowed": _binder_summary_content_unit(slot, without_marker),
                "probe_is_not_a_proposed_source_edit": True}
            findings.append(finding)
            print(json.dumps(finding, ensure_ascii=False), flush=True)
save("binding-probes.json", findings)
queries = ["รหัสผ่านตามนโยบายความปลอดภัยต้องยาวอย่างน้อยเท่าไร",
           "รหัสผ่านตามนโยบายความปลอดภัยต้องยาวอย่างน้อยกี่ตัวอักษร"]
plans = [{"query": q, "plan": payload(build_query_plan(q))} for q in queries]
save("scalar-projection-probes.json", plans)
for entry in plans:
    plan = entry["plan"]
    print(plan["answer_spec"]["answer_shape"], plan["evidence_slot_plan"]["decomposition_reason"],
          [s["property"] for s in plan["evidence_slot_plan"]["slots"]])
