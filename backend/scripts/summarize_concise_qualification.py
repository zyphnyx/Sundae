"""Summarize immutable custom live captures; quality judgments remain explicit."""
import hashlib
import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "backend/evaluation/concise_answers/20260908"
LABEL = "qualification-20260909"


def read(name):
    return json.loads((OUT / name).read_text(encoding="utf-8"))


def main():
    lock = read("cases-lock.json")
    assert hashlib.sha256((OUT / "cases.json").read_bytes()).hexdigest() == lock["sha256"]
    fingerprint = read(f"{LABEL}-fingerprint.json")
    changed = [p for p, h in fingerprint.items()
               if hashlib.sha256((ROOT / p).read_bytes()).hexdigest() != h]
    prior = {r["id"]: r for r in read("case-review.json")}
    rows = []
    for case in read("cases.json"):
        before = read(f"live-{case['id']}.json")
        live = read(f"{LABEL}-{case['id']}.json")
        turn = live.get("turn", {})
        planned = turn.get("planned", {})
        slots = planned.get("plan", {}).get("evidence_slot_plan", {})
        acquisition = planned.get("rag_result", {}).get("slot_acquisition_trace") or {}
        rows.append({
            **{key: case[key] for key in ("id", "partition", "category", "query", "required_facts", "long_answer_justified")},
            "execution_status": live.get("execution_status"),
            "answer": turn.get("answer"),
            "strategy": live.get("measurements", {}).get("strategy"),
            "before_chars": before["measurements"]["final_chars"],
            "after_chars": live.get("measurements", {}).get("final_chars"),
            "before_strategy": before["measurements"]["strategy"],
            "previously_verbose": prior[case["id"]]["unnecessarily_verbose_or_extraneous"],
            "model_calls": len(live.get("model_calls", [])),
            "incomplete_model_calls": sum("response" not in c for c in live.get("model_calls", [])),
            "acquisition_path": acquisition.get("acquisition_path"),
            "binding_rejections": acquisition.get("per_slot_binding_rejection_reason", []),
            "operation": slots.get("operation"),
            "obligations": [{k: s.get(k) for k in ("property", "obligation_kind", "subject")} for s in slots.get("slots", [])],
        })
    verbose = [r for r in rows if r["previously_verbose"]]
    before_median = statistics.median(r["before_chars"] for r in verbose)
    after_median = statistics.median(r["after_chars"] for r in verbose)
    summary = {
        "label": LABEL, "cases": len(rows), "changed_since_run": changed,
        "captured": sum(r["execution_status"] == "captured" for r in rows),
        "strategy_counts": {s: sum(r["strategy"] == s for r in rows) for s in sorted({r["strategy"] for r in rows})},
        "incomplete_model_calls": sum(r["incomplete_model_calls"] for r in rows),
        "verbose_before_median_chars": before_median,
        "verbose_after_median_chars": after_median,
        "verbose_median_reduction_percent": round(100 * (1 - after_median / before_median), 1),
        "quality_gate": "Manual fact/scope/coverage review required; strategy labels and length are not quality scores",
    }
    (OUT / f"{LABEL}-comparison.json").write_text(json.dumps({"summary": summary, "cases": rows}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
