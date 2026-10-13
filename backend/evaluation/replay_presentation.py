"""Paired cached presentation experiment. Never changes production or source cache."""
from __future__ import annotations
import argparse
import copy
import hashlib
import json
import statistics
import threading
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.services.answer_presentation import answer_message
from app.services.system_notices import SystemNotice, inline_notices, public_notices
from evaluation.deepeval_runner_integrity import answerability, evaluate_record, load_cache
from types import SimpleNamespace


def presentation_pair(case, record):
    original = record.get("generated_answer") or record.get("answer") or ""
    message = answer_message("degraded", case["query"])
    prefix = message + "\n"
    changed = original.startswith(prefix)
    content = original[len(prefix):] if changed else original
    notices = public_notices(SimpleNamespace(system_notices=(SystemNotice("source_quality_degraded", message),) if changed else ()))
    baseline, candidate = copy.deepcopy(record), copy.deepcopy(record)
    baseline["generated_answer"] = inline_notices(content, notices)
    candidate["generated_answer"] = content
    candidate["system_notices"] = notices
    assert baseline["generated_answer"] == original
    return baseline, candidate, changed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cached-raw", type=Path, default=Path("scratch/master-33-final/raw.json"))
    parser.add_argument("--dataset", type=Path, default=Path("backend/evaluation/datasets/golden_qa_master_33.json"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--score", action="store_true", help="Calls external Gemini judge; default only prepares auditable pairs")
    parser.add_argument("--resume", action="store_true", help="Continue the same fixed experiment from its incremental log")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if args.rounds < 1 or args.workers < 1:
        parser.error("rounds and workers must be positive")
    if not args.resume and (args.output.exists() or args.output.with_suffix(".jsonl").exists()):
        parser.error("output already exists; choose a new run path")
    cases = [dict(c, answerable=answerability(c)) for c in json.loads(args.dataset.read_bytes())]
    lookup, cache_meta = load_cache(args.cached_raw, cases)
    pairs = [(c, *presentation_pair(c, lookup[c["id"]])) for c in cases]
    report = {"experiment": "paired_presentation_replay", "qualification": "pending_live_delivery_and_independent_holdout", "cache": cache_meta, "dataset_sha256": hashlib.sha256(args.dataset.read_bytes()).hexdigest(), "rounds": args.rounds, "scored": args.score,
              "groups": {"affected_answerable": sum(c["answerable"] and changed for c,_,_,changed in pairs), "unchanged_answerable": sum(c["answerable"] and not changed for c,_,_,changed in pairs), "negative": sum(not c["answerable"] for c,_,_,_ in pairs)},
              "pairs": [{"case_id": c["id"], "changed": changed, "baseline_answer": b["generated_answer"], "candidate_answer": n["generated_answer"], "notices": n["system_notices"]} for c,b,n,changed in pairs]}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    # Reserve the output before creating a judge or making any external calls.
    if args.resume:
        existing = json.loads(args.output.read_text(encoding="utf-8-sig"))
        for key in ("cache", "dataset_sha256", "rounds", "pairs"):
            if existing[key] != report[key]:
                parser.error(f"resume mismatch: {key}")
    else:
        with args.output.open("x", encoding="utf-8") as output:
            json.dump(report, output, ensure_ascii=False, indent=2)
    rows = []
    if args.score:
        from dotenv import load_dotenv
        load_dotenv("backend/.env")
        from evaluation.run_deepeval_master33 import RotatedGeminiEvaluator
        evaluator = RotatedGeminiEvaluator()
        report["judge_model"] = evaluator.get_model_name()
        log_path = args.output.with_suffix(".jsonl")
        if args.resume and log_path.exists():
            rows = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        completed = {(r["case_id"], r["round"], r["variant"]) for r in rows}
        stopped = threading.Event()
        def score_pair(round_index, index, pair):
            case, baseline, candidate, changed = pair
            local_evaluator = RotatedGeminiEvaluator()
            variants = [("baseline", baseline), ("candidate", candidate)]
            if (round_index + index) % 2:
                variants.reverse()
            for variant, record in variants:
                if stopped.is_set():
                    return
                if (case["id"], round_index + 1, variant) in completed:
                    continue
                row = evaluate_record(case, record, local_evaluator)
                row.update(round=round_index + 1, variant=variant, presentation_changed=changed)
                yield row
                reasons = " ".join(str(row.get(f"{metric}_reason", "")) for metric in ("faithfulness", "relevancy"))
                if "429" in reasons or "RESOURCE_EXHAUSTED" in reasons:
                    stopped.set()
                    return
        # Each pair retains its alternating order. Workers use independent judges.
        # Persist each result immediately so interruption does not repeat paid calls.
        import queue
        updates = queue.Queue()
        def job(rnd, index, pair):
            for row in score_pair(rnd, index, pair):
                updates.put(row)
        with log_path.open("a" if args.resume else "x", encoding="utf-8") as log, ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(job, rnd, index, pair) for rnd in range(args.rounds) for index, pair in enumerate(pairs) if any((pair[0]["id"], rnd + 1, v) not in completed for v in ("baseline", "candidate"))]
            while any(not future.done() for future in futures) or not updates.empty():
                try:
                    row = updates.get(timeout=1)
                except queue.Empty:
                    continue
                rows.append(row)
                log.write(json.dumps(row, ensure_ascii=False) + "\n")
                log.flush()
                print(f"completed {len(rows)}/{len(pairs) * args.rounds * 2}", flush=True)
            for future in futures:
                future.result()
        report["results"] = rows
        report["status"] = "complete" if len(rows) == len(pairs) * args.rounds * 2 else "incomplete_judge_quota"
        report["summary"] = {}
        for group, predicate in {"affected_answerable": lambda r: r["answerable"] and r["presentation_changed"], "unchanged_answerable": lambda r: r["answerable"] and not r["presentation_changed"], "negative": lambda r: not r["answerable"]}.items():
            report["summary"][group] = {}
            for metric in ("relevancy", "faithfulness"):
                matched = []
                for c,_,_,_ in pairs:
                    for rnd in range(1, args.rounds + 1):
                        subset = [r for r in rows if r["case_id"] == c["id"] and r["round"] == rnd and predicate(r)]
                        if len(subset) == 2 and all(r[f"{metric}_status"] == "completed" for r in subset):
                            values = {r["variant"]: r[f"{metric}_score"] for r in subset}
                            matched.append(values["candidate"] - values["baseline"])
                report["summary"][group][metric] = {"valid_pairs": len(matched), "mean_delta": statistics.mean(matched) if matched else None, "metric_errors": sum(predicate(r) and r[f"{metric}_status"] == "error" for r in rows)}
        with args.output.open("w", encoding="utf-8") as output:
            json.dump(report, output, ensure_ascii=False, indent=2)
    print(json.dumps(report["groups"]))
    if args.score and report.get("status") != "complete":
        raise SystemExit("Replay incomplete; consult the preserved results and metric errors.")


if __name__ == "__main__":
    main()
