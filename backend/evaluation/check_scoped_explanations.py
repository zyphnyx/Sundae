"""Local, synthetic development evidence for STRUCTURAL_SCOPE_DRIFT.

Uses the actual planner, Lean generator and reviewer without database writes.
Captured source resolution is local; this is not production retrieval qualification.
"""
import argparse
import asyncio
from dataclasses import asdict, replace
import json
from pathlib import Path

from app.core.config import get_settings
from app.services import lean_answer as lean
from app.services.locator_navigation import navigate_locator_plan
from app.services.locator_resolver import resolve_locator_plan_against_parents
from app.services.query_orchestrator import PlannedRetrieval, build_semantic_query_plan, query_plan_from_metadata
from app.services.query_transformer import fallback_transformed_query
from app.services.rag_pipeline import RerankedResult
from app.services.semantic_query_planner import AuthorizedDocument, plan_semantic_query
from app.services.vector_search import RetrievedParentChunk


OUTPUT = Path("scratch/step2-scoped-explanations-live.json")
DOCUMENTS = [
    ("chamber-guide.pdf", 241, "Disconnect power before cleaning the chamber.",
     "Wear gloves when replacing the chamber filter."),
    ("equipment-loan.pdf", 318, "Return borrowed equipment to the storage desk.",
     "Report damaged equipment to the desk attendant."),
]


async def main(cached_plans=None, output=OUTPUT):
    settings = get_settings()
    results = {"failure_class": "STRUCTURAL_SCOPE_DRIFT", "qualification": "pending",
               "model": settings.llm_model, "planner_model": settings.query_transform_model,
               "production_retrieval_exercised": False, "cached_plans": str(cached_plans) if cached_plans else None,
               "planner_cases": [], "answers": []}
    cache = {item["query"]: item for item in json.loads(cached_plans.read_text(encoding="utf-8"))["planner_cases"]} if cached_plans else {}
    output.parent.mkdir(parents=True, exist_ok=True)

    def save():
        output.write_text(json.dumps(results, ensure_ascii=False, indent=2, default=str), encoding="utf-8")

    for index, (name, number, body, next_body) in enumerate(DOCUMENTS):
        document = AuthorizedDocument(id=f"synthetic-{index}", name=name, status="ready",
                                      active_ingestion_run_id="synthetic-active")
        heading = f"Article {number}"
        cases = [
            (f"What does {heading} say in {name}?", {"section_lookup", "fact_qa"}, "extract"),
            (f"อธิบายข้อ {number} ใน {name}", {"section_lookup"}, "explain"),
            (f"สรุปข้อ {number} ใน {name}", {"section_lookup"}, "summarize"),
            (f"Compare {heading} and Article {number + 1} in {name}.", {"comparison"}, "compare"),
            (f"Summarize the entire document {name}, emphasizing {heading}.", {"document_overview"}, "summarize"),
            (f"Explain Article {number + 8} in {name}.", {"section_lookup"}, "explain"),
        ]
        explanation_plan = None
        for query, expected_intents, operation in cases:
            private = {}

            async def planner(**kwargs):
                decision = await plan_semantic_query(**kwargs, private_trace=private)
                private["decision"] = asdict(decision)
                return decision

            try:
                if cached_plans:
                    item = cache[query]
                    private = item["private"]
                    plan = query_plan_from_metadata(original_query=query, metadata=item["plan"])
                else:
                    plan = await build_semantic_query_plan(query, organization_id="synthetic-org",
                        bot_id="synthetic-bot", authorized_documents=(document,), semantic_plan_fn=planner)
                decision = private["decision"]
                passed = decision["intent"] in expected_intents and decision["operation"] == operation
                if decision["intent"] == "section_lookup":
                    passed = passed and bool(plan.locator_plan.mentions) and any(
                        slot.locator_constraints for slot in plan.evidence_slot_plan.required_slots)
                results["planner_cases"].append({"query": query, "passed": passed,
                    "plan": plan.user_message_metadata, "private": private})
                if operation == "explain" and f"ข้อ {number}" in query:
                    explanation_plan = plan
                print(f"Planner: {decision['intent']} / {operation} / passed={passed}", flush=True)
            except Exception as exc:
                results["planner_cases"].append({"query": query, "passed": False,
                    "error": f"{type(exc).__name__}: {exc}", "private": private})
                print(f"Planner failed: {type(exc).__name__}", flush=True)
            save()
        if explanation_plan is None:
            continue
        parent = RetrievedParentChunk(id=f"synthetic-parent-{index}", document_id=document.id,
            document_name=name, ingestion_run_id="synthetic-active", chunk_index=0,
            text=f"{heading}\n\n{body}\n\nArticle {number + 1}\n\n{next_body}")
        try:
            locator = resolve_locator_plan_against_parents(explanation_plan.locator_plan, [parent])
            navigation = await navigate_locator_plan(locator, organization_id="synthetic-org",
                bot_id="synthetic-bot", context_budget_chars=8000)
            parents = list(navigation.parent_chunks)
            p = PlannedRetrieval(replace(explanation_plan, locator_plan=locator),
                fallback_transformed_query(explanation_plan.standalone_query, "synthetic"), [],
                RerankedResult(parents, [x.text for x in parents]), locator_plan=locator,
                structural_navigation=navigation, answer_path="lean")
            p = lean.prepare_lean_context(p)
            trace = {}
            raw = await lean.generate_lean_response(p, trace=trace)
            answer = await lean.finalize_lean_response(raw, p, trace=trace)
            passed = bool(answer.answer and answer.scope_complete and not answer.partial)
            results["answers"].append({"document": name, "passed": passed, "raw": raw,
                "result": asdict(answer), "trace": trace, "sources": [asdict(x) for x in parents]})
            print(f"Answer: passed={passed} / reason={answer.rejection_reason}", flush=True)
        except Exception as exc:
            results["answers"].append({"document": name, "passed": False,
                "error": f"{type(exc).__name__}: {exc}"})
        save()
    results["completed"] = True
    save()
    print(f"Saved: {output}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cached-plans", type=Path)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    asyncio.run(main(args.cached_plans, args.output))
