"""Compare frozen baseline and final live captures without changing cases."""
import hashlib
import json
import statistics
from scripts.concise_answers_diagnosis import OUT, ROOT, save


def main():
    cases = json.loads((OUT / "cases.json").read_text(encoding="utf-8"))
    lock = json.loads((OUT / "cases-lock.json").read_text(encoding="utf-8"))
    assert hashlib.sha256((OUT / "cases.json").read_bytes()).hexdigest() == lock["sha256"]
    fingerprints = json.loads((OUT / "concise-final-fingerprint.json").read_text())
    assert all(hashlib.sha256((ROOT / p).read_bytes()).hexdigest() == h
               for p, h in fingerprints.items())
    baseline_review = {c["id"]: c for c in json.loads((OUT / "case-review.json").read_text())}
    rows = []
    for case in cases:
        before = json.loads((OUT / f"live-{case['id']}.json").read_text(encoding="utf-8"))
        after = json.loads((OUT / f"concise-final-{case['id']}.json").read_text(encoding="utf-8"))
        assert after["execution_status"] == "captured"
        b, a = before["measurements"], after["measurements"]
        rows.append({"id": case["id"], "partition": case["partition"],
            "query": case["query"], "required_facts": case["required_facts"],
            "before_answer": before["turn"]["answer"], "after_answer": after["turn"]["answer"],
            "before_chars": b["final_chars"], "after_chars": a["final_chars"],
            "before_strategy": b["strategy"], "after_strategy": a["strategy"],
            "model_call_delta": a["model_calls"] - b["model_calls"],
            "incomplete_model_calls": sum("response" not in call for call in after.get("model_calls", [])),
            "previously_verbose": baseline_review[case["id"]]["unnecessarily_verbose_or_extraneous"]})
    substantive = {"validated_model", "source_quality_degraded"}
    verbose = [r for r in rows if r["previously_verbose"]]
    summary = {"cases": len(rows),
        "new_refusals": [r["id"] for r in rows if r["before_strategy"] in substantive
                         and r["after_strategy"] not in substantive],
        "before_substantive": sum(r["before_strategy"] in substantive for r in rows),
        "after_substantive": sum(r["after_strategy"] in substantive for r in rows),
        "cases_with_incomplete_model_calls": [r["id"] for r in rows if r["incomplete_model_calls"]],
        "verbose_before_median_chars": statistics.median(r["before_chars"] for r in verbose),
        "verbose_after_median_chars": statistics.median(r["after_chars"] for r in verbose),
        "quality_gate": "Requires manual fact review; length reduction is not a correctness score"}
    save("concise-final-comparison.json", {"summary": summary, "cases": rows})
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
