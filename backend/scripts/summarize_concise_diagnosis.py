"""Summarize frozen observations; never substitute replay projections for live."""
import collections
import hashlib
import json
import statistics
from scripts.concise_answers_diagnosis import OUT, ROOT, save

cases = json.loads((OUT / "cases.json").read_text(encoding="utf-8"))
traces = [json.loads((OUT / f"live-{case['id']}.json").read_text(encoding="utf-8")) for case in cases]
fingerprint = json.loads((OUT / "baseline-fingerprint.json").read_text(encoding="utf-8"))
changed = [path for path, digest in fingerprint["production_sha256"].items()
           if hashlib.sha256((ROOT / path).read_bytes()).hexdigest() != digest]
assert not changed, changed
correct_coverage = {"CONCISE-01", "CONCISE-02", "CONCISE-04", "CONCISE-12", "CONCISE-13", "CONCISE-31", "CONCISE-32"}
unnecessary_detail = {"CONCISE-04", "CONCISE-09", "CONCISE-10", "CONCISE-12", "CONCISE-13", "CONCISE-30"}
reviews = []
for case, trace in zip(cases, traces):
    measure = trace["measurements"]
    draft = trace.get("generation_trace", {}).get("canonical_answer_draft", {})
    substantive = measure["strategy"] not in {"no_evidence", "structure_status", "fallback", "clarification"}
    reviews.append({"id": case["id"], "partition": case["partition"], "category": case["category"],
        "execution_status": trace["execution_status"], "substantive": substantive,
        "generator_chars": measure["generator_chars"], "canonical_chars": len(draft.get("rendered_answer", "")),
        "final_chars": measure["final_chars"], "strategy": measure["strategy"],
        "acquisition_decision": trace["turn"]["planned"]["rag_result"]["decision"],
        "manual_required_fact_review": "satisfied" if case["id"] in correct_coverage else "not_satisfied",
        "manual_review_method": "assistant inspection against pre-frozen source-backed requirements; not an independent external judge",
        "unnecessarily_verbose_or_extraneous": case["id"] in unnecessary_detail,
        "trace": f"live-{case['id']}.json"})
save("case-review.json", reviews)
summary = {
    "stage": "diagnosis_review_checkpoint", "case_count": len(traces),
    "capture_errors": sum(t["execution_status"] != "captured" for t in traces),
    "substantive_answers": sum(r["substantive"] for r in reviews),
    "strategy_counts": dict(collections.Counter(r["strategy"] for r in reviews)),
    "acquisition_decisions": dict(collections.Counter(r["acquisition_decision"] for r in reviews)),
    "manual_required_fact_satisfied": len(correct_coverage),
    "manual_review_is_not_official_benchmark_score": True,
    "existing_tests": {"passed": 151, "artifact": "baseline-tests.xml"},
    "production_files_changed_since_fingerprint": changed,
    "execution_scope": "Live production core (nonstream, no session persistence); LINE payload projected locally; HTTP/UI and real LINE delivery not exercised.",
    "replay": {"matched_live_answers": 5, "cases": 5, "generation_or_retrieval_rerun": False,
               "short_first_bullet_accepted_without_fallback": 0, "candidate_live_improvement_proven": False},
    "primary_mechanism": "Numbered substantive source clause is rejected as a heading before source-unit binding; canonical fallback adopts unrelated bound units.",
    "primary_mechanism_scope": "Directly proven for CONCISE-09; do not generalize to all failures.",
    "additional_mechanisms": ["Scalar password-length query reparsed into ID/policy record obligations", "Fallback may be shorter yet omit requested steps", "Generic ambiguous question answered as WFH without clarification"],
    "no_new_detail_level_field_justified": True,
    "benchmark_runs": 0, "cloud_mutations": False, "messages_sent": False,
    "latency_median_seconds": statistics.median(t["elapsed_seconds"] for t in traces),
}
save("diagnosis-summary.json", summary)
save("artifact-sha256.json", {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
    for p in sorted(OUT.iterdir()) if p.is_file() and p.name != "artifact-sha256.json"})
print(json.dumps(summary, ensure_ascii=True, indent=2))
