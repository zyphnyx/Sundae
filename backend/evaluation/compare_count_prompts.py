"""Development-only paired generation on frozen contexts; never a qualification run."""
import argparse
import ast
import asyncio
from dataclasses import replace, asdict
import hashlib
import json
from pathlib import Path

import httpx

from app.services import lean_answer as lean
from app.services.answer_spec import answer_spec_from_dict, AnswerShape, AnswerSpecification, RequestedField
from app.services.query_orchestrator import PlannedRetrieval, build_query_plan
from app.services.query_transformer import fallback_transformed_query
from app.services.rag_pipeline import RerankedResult
from app.services.vector_search import RetrievedParentChunk

PROMPTS = ("_GENERATION_PROMPT", "_TABLE_GENERATION_PROMPT", "_LOCATOR_GENERATION_PROMPT", "_SUMMARY_GENERATION_PROMPT")


def baseline_prompts(path):
    tree = ast.parse(Path(path).read_text(encoding="utf-8-sig"))
    assignments = [node for node in tree.body if isinstance(node, ast.Assign)
                   and any(isinstance(t, ast.Name) and t.id in PROMPTS for t in node.targets)]
    namespace = {}
    exec(compile(ast.Module(body=assignments, type_ignores=[]), str(path), "exec"), namespace)
    return {key: namespace[key] for key in PROMPTS}


def make_plan(texts, query, spec):
    plan = replace(build_query_plan(query), answer_spec=spec)
    parents = [RetrievedParentChunk(id=f"frozen-{i}", document_id=f"document-{i}",
        text=text, ingestion_run_id="frozen") for i, text in enumerate(texts)]
    return PlannedRetrieval(plan, fallback_transformed_query(query, "frozen"), [],
        RerankedResult(parents, texts), answer_path="lean")


async def compare(args):
    settings = lean.get_settings()
    if settings.llm_model != "qwen3.5:9b":
        raise ValueError("Configured model differs from the authorized comparison model")
    endpoint = settings.ollama_base_url.rstrip("/")
    async def digest():
        async with httpx.AsyncClient(timeout=15) as client:
            response = await client.get(endpoint + "/api/tags")
            response.raise_for_status()
            return next(m["digest"] for m in response.json()["models"]
                        if m.get("name") == settings.llm_model)
    model_digest = await digest()
    cache_path = Path(args.cached_raw)
    cache_bytes = cache_path.read_bytes()
    row = next(r for r in json.loads(cache_bytes) if r["id"] == "CASE-REAL-NT-SCHOLARSHIP-01")
    if row["generation_provenance"]["split"] != "dev":
        raise ValueError("Only development cache is permitted")
    spec = AnswerSpecification(AnswerShape.RECORD, operation="extract", cardinality="all",
        requested_fields=(RequestedField("total", "total eligible quantity", required=True),
                          RequestedField("items", "eligible category or member names", required=True)))
    examples = [
        (row["id"], make_plan(row["retrieved_contexts"], row["query"], answer_spec_from_dict(row["answer_spec"]))),
        ("synthetic-stated", make_plan(["Total intake is 30 trainees. Courses: Carpentry 15, Pottery 10, Sewing 5."],
            "What courses are offered and how many trainees are admitted?", spec)),
        ("synthetic-enumerated", make_plan(["Committee members: Iris Lane, Owen Brook, Vera Pine."],
            "How many committee members are there and who are they?", replace(spec, operation="count"))),
    ]
    variants = {"baseline": baseline_prompts(args.baseline_source),
                "candidate": {key: getattr(lean, key) for key in PROMPTS}}
    def fingerprint(value):
        return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    report = {"label": "controlled comparison on cached context", "qualification": "pending",
        "historical_replay_parity_proven": False, "model_digest": model_digest,
        "cache_sha256": hashlib.sha256(cache_bytes).hexdigest(), "rounds": 3,
        "settings": {"temperature": 0, "num_ctx": settings.ollama_num_ctx,
                     "output_tokens": settings.rag_lean_output_tokens},
        "prompt_hashes": {v: fingerprint(p) for v, p in variants.items()},
        "context_hashes": {name: fingerprint(lean._user_payload(p, p.rag_result.parent_chunks, unit_ids=True))
                           for name, p in examples}, "status": "running", "results": []}
    output = Path(args.output)
    def save():
        output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    save()
    try:
        for round_number in range(1, 4):
            for name, planned in examples:
                order = ("baseline", "candidate") if round_number % 2 else ("candidate", "baseline")
                for variant in order:
                    if await digest() != model_digest:
                        raise ValueError("Model digest changed during comparison")
                    for key, value in variants[variant].items():
                        setattr(lean, key, value)
                    trace = {}
                    raw = await lean.generate_lean_response(planned, system_prompt="", trace=trace)
                    result = await lean.finalize_lean_response(raw, planned, trace=trace)
                    report["results"].append({"round": round_number, "case": name, "variant": variant,
                        "raw": raw, "finalization": asdict(result), "trace": trace})
                    save()
                    print(f"{round_number} {name} {variant}: {result.rejection_reason or ('answered' if result.answer else 'refused')}", flush=True)
        if await digest() != model_digest or cache_path.read_bytes() != cache_bytes:
            raise ValueError("Frozen input or model changed")
        report["status"] = "completed"
    except Exception as exc:
        report["status"] = "incomplete"
        report["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        for key, value in variants["candidate"].items():
            setattr(lean, key, value)
        save()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline-source", required=True)
    parser.add_argument("--cached-raw", required=True)
    parser.add_argument("--output", required=True)
    asyncio.run(compare(parser.parse_args()))
