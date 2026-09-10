"""Offline frozen-state replay and separately labeled replanning projections.

Never retrieves, generates, judges, repairs bindings, or writes over captures.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from app.services.grounded_answer import finalize_generated_answer
from app.services.query_orchestrator import PlannedRetrieval, build_query_plan
from scripts.concise_answers_diagnosis import payload
from scripts.probe_concise_canonical import hydrate


def audit(capture: dict) -> dict:
    frozen = hydrate(PlannedRetrieval, capture["turn"]["planned"])
    old = capture["turn"]
    # Early exits have no captured generator output. Do not substitute the
    # delivered answer and then call that an exact generation replay.
    final = (finalize_generated_answer(
        capture["generator_output"], frozen,
        canonical_draft=capture.get("generation_trace", {}).get("canonical_answer_draft"),
    ) if "generator_output" in capture else None)
    replanned = build_query_plan(frozen.plan.original_query, previous_query=frozen.plan.previous_query)
    return {
        "case_id": capture["case_id"],
        "frozen_state_replay": ({
            "answer_equal": final.answer == old["answer"],
            "strategy_equal": final.strategy.value == old["answer_strategy"],
            "rejection_equal": final.rejection_reason == old["answer_rejection_reason"],
            "sources_equal": [p.id for p in final.parent_chunks] == [p["id"] for p in old["parent_chunks"]],
            "result": payload(final),
        } if final is not None else {"skipped": "no captured generator output; early exit requires its own contract test"}),
        "replanning_projection_not_live": {
            "old_spec": payload(frozen.plan.answer_spec),
            "new_spec": payload(replanned.answer_spec),
            "old_slots": payload(frozen.plan.evidence_slot_plan),
            "new_slots": payload(replanned.evidence_slot_plan),
            "old_locators": payload(frozen.plan.locator_plan),
            "new_locators": payload(replanned.locator_plan),
            "captured_parent_count": len(frozen.rag_result.parent_chunks),
            "limitation": "Plan comparison only; no source recovery, rebinding, acquisition or generation",
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--captures", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output already exists; use a new immutable artifact name")
    paths = sorted(args.captures.glob("qualification-20260909-CONCISE-*.json"))
    if not paths:
        parser.error("no supported captures found")
    rows = [audit(json.loads(p.read_text(encoding="utf-8"))) for p in paths]
    result = {
        "execution_kind": "offline_frozen_replay_and_separate_replanning_projection",
        "replay_live_parity_proven": False,
        "capture_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
        "production_sha256": {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in (Path(__file__).resolve().parents[1] / "app").rglob("*.py")},
        "cases": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as out:
        json.dump(result, out, ensure_ascii=False, indent=2)
    differences = [r["case_id"] for r in rows if not all(v for k, v in r["frozen_state_replay"].items() if k.endswith("_equal"))]
    print(json.dumps({"captures": len(rows), "replayed": sum("skipped" not in r["frozen_state_replay"] for r in rows), "frozen_replay_differences": differences}))


if __name__ == "__main__":
    main()
